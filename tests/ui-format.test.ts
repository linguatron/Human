import { describe, it, expect } from 'vitest';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import type { Poi } from '../src/anatomy/types';
import type { Region } from '../src/app/state';
import { MAX_SCALE, MIN_SCALE } from '../src/app/state';
import {
  describeRegion, distanceToBody, formatCount, formatLength, formatScale, formatSig2, formatSpeed, fpsLevel,
  groupPois, highlightRange, isAutoShrunk, isFarFromBody, logPosition, normalizeSearch, plural, poiEffects,
  poiScore, roundSig, searchTokens, sizeComparison, systemName, FAR_FROM_BODY,
} from '../src/ui/format';
import { BUILTIN_POIS } from '../src/data/pois';
import { DOCUMENTED_CODES, FLIGHT_KEYS, HINT_KEYS, UI_KEYS } from '../src/ui/keys';
import {
  BODY_BOUNDS, MAP_VIEWS, bodyFitScale, bodyShapes, computeWindows, lerpWindow, limbShapes, organShapes,
  shapePath, toPixels, type MapView, type PanelRect,
} from '../src/ui/silhouette';
import { simplifyLoop, traceOutlines } from '../src/ui/scanSilhouette';

const N = ' ';

describe('number formatting', () => {
  it('rounds to significant digits', () => {
    expect(roundSig(0.0012345, 2)).toBe(0.0012);
    expect(roundSig(987, 2)).toBe(990);
    expect(roundSig(0.3 * 3, 2)).toBe(0.9);
    expect(roundSig(0, 2)).toBe(0);
    expect(formatSig2(2)).toBe('2,0');
    expect(formatSig2(25)).toBe('25');
    expect(formatSig2(250)).toBe('250');
    expect(formatSig2(0.5)).toBe('0,50');
  });

  it('formats observer sizes in м / см / мм / мкм with 2 significant digits', () => {
    expect(formatScale(0.25)).toBe(`25${N}см`);
    expect(formatScale(2)).toBe(`2,0${N}м`);
    expect(formatScale(1.5)).toBe(`1,5${N}м`);
    expect(formatScale(0.1)).toBe(`10${N}см`);
    expect(formatScale(0.03)).toBe(`3,0${N}см`);
    expect(formatScale(0.0012)).toBe(`1,2${N}мм`);
    expect(formatScale(0.0048)).toBe(`4,8${N}мм`);
    expect(formatScale(0.00025)).toBe(`250${N}мкм`);
    expect(formatScale(7.5e-6)).toBe(`7,5${N}мкм`);
    expect(formatScale(MIN_SCALE)).toBe(`5,0${N}мкм`);
    expect(formatScale(MAX_SCALE)).toBe(`2,0${N}м`);
  });

  it('picks the unit after rounding (no «10 мм» / «100 см»)', () => {
    expect(formatLength(0.009996)).toBe(`1,0${N}см`);
    expect(formatLength(0.99996)).toBe(`1,0${N}м`);
    expect(formatLength(0.0009996)).toBe(`1,0${N}мм`);
  });

  it('handles degenerate lengths', () => {
    expect(formatLength(0)).toBe(`0${N}м`);
    expect(formatLength(-1)).toBe(`0${N}м`);
    expect(formatLength(Number.NaN)).toBe('—');
    expect(formatLength(Number.POSITIVE_INFINITY)).toBe('—');
  });

  it('formats speeds', () => {
    expect(formatSpeed(0)).toBe(`0${N}м/с`);
    expect(formatSpeed(1e-12)).toBe(`0${N}м/с`);
    expect(formatSpeed(1)).toBe(`1,0${N}м/с`);
    expect(formatSpeed(0.0048)).toBe(`4,8${N}мм/с`);
    expect(formatSpeed(2e-5)).toBe(`20${N}мкм/с`);
  });

  it('formats counts', () => {
    expect(formatCount(950)).toBe('950');
    expect(formatCount(12345)).toBe(`12${N}тыс.`);
    expect(formatCount(1_240_000)).toBe(`1,2${N}млн`);
    expect(formatCount(-1)).toBe('—');
  });

  it('russian plurals', () => {
    expect(plural(1, 'точка', 'точки', 'точек')).toBe('точка');
    expect(plural(3, 'точка', 'точки', 'точек')).toBe('точки');
    expect(plural(5, 'точка', 'точки', 'точек')).toBe('точек');
    expect(plural(11, 'точка', 'точки', 'точек')).toBe('точек');
    expect(plural(21, 'точка', 'точки', 'точек')).toBe('точка');
    expect(plural(112, 'точка', 'точки', 'точек')).toBe('точек');
  });

  it('auto-scale marker only when shrunk', () => {
    expect(isAutoShrunk(true, 0.001, 0.01)).toBe(true);
    expect(isAutoShrunk(true, 0.0099, 0.01)).toBe(false);
    expect(isAutoShrunk(false, 0.001, 0.01)).toBe(false);
  });

  it('size comparisons and log ruler', () => {
    expect(sizeComparison(1.75)).toBe('с человека');
    expect(sizeComparison(0.006)).toBe('с муравья');
    expect(sizeComparison(7.5e-6)).toBe('с эритроцит');
    expect(sizeComparison(MIN_SCALE)).toBe('с эритроцит');
    expect(sizeComparison(0)).toBe('');
    expect(logPosition(MIN_SCALE, MIN_SCALE, MAX_SCALE)).toBe(0);
    expect(logPosition(MAX_SCALE, MIN_SCALE, MAX_SCALE)).toBe(1);
    expect(logPosition(10, MIN_SCALE, MAX_SCALE)).toBe(1);
    const mid = logPosition(Math.sqrt(MIN_SCALE * MAX_SCALE), MIN_SCALE, MAX_SCALE);
    expect(mid).toBeCloseTo(0.5, 6);
  });

  it('fps levels', () => {
    expect(fpsLevel(60)).toBe('ok');
    expect(fpsLevel(30)).toBe('warn');
    expect(fpsLevel(12)).toBe('bad');
  });
});

describe('region text', () => {
  const label = { key: 'liver', name: 'Печень', system: 'digestive' as const, desc: '…' };
  const r = (where: Region['where'], withLabel = true, layer?: Region['layer']): Region =>
    ({ lid: withLabel ? 3 : 0, label: withLabel ? label : null, where, layer });

  it('describes every kind of place', () => {
    expect(describeRegion(r('outside')).line).toBe('Снаружи — рядом: Печень');
    expect(describeRegion(r('lumen')).kicker).toBe('Внутри полости');
    expect(describeRegion(r('lumen')).title).toBe('Печень');
    expect(describeRegion(r('cavity')).line).toBe('Полость тела — рядом: Печень');
    expect(describeRegion(r('solid')).kicker).toBe('Внутри структуры (сквозь стены)');
  });

  it('has fallbacks without a label', () => {
    expect(describeRegion(r('outside', false)).title).toBe('Вне тела');
    expect(describeRegion(r('outside', false)).kicker).toBe('Снаружи');
    expect(describeRegion(r('cavity', false)).title).toBe('Между органами');
    expect(describeRegion(r('solid', false, 'skeleton')).title).toBe('Скелет');
    expect(describeRegion(r('lumen', false)).title).toBe('Полость');
  });

  it('drops «рядом: …» far from the body', () => {
    const far = describeRegion(r('outside'), true);
    expect(far.kicker).toBe('Снаружи');
    expect(far.title).toBe('Тело человека');
    expect(far.label).toBeNull();
    // inside the body the flag is irrelevant
    expect(describeRegion(r('lumen'), true).title).toBe('Печень');
  });

  it('measures the distance to the body box with hysteresis', () => {
    expect(distanceToBody([0, 1, 0])).toBe(0);
    expect(distanceToBody([0, 1, 1.23])).toBeCloseTo(1, 9);
    expect(distanceToBody([0.37 + 0.3, 1.765 + 0.4, 0])).toBeCloseTo(0.5, 9);
    expect(distanceToBody([Number.NaN, 0, 0])).toBe(Infinity);
    const overview = BUILTIN_POIS.find((p) => p.id === 'overview')!;
    const face = BUILTIN_POIS.find((p) => p.id === 'outside_face')!;
    expect(isFarFromBody(distanceToBody(overview.pos), false)).toBe(true);
    expect(isFarFromBody(distanceToBody(face.pos), false)).toBe(false);
    expect(isFarFromBody(FAR_FROM_BODY, false)).toBe(false);
    expect(isFarFromBody(FAR_FROM_BODY, true)).toBe(true);
  });

  it('system names tolerate unknown ids', () => {
    expect(systemName('respiratory')).toBe('Дыхательная система');
    expect(systemName('nope')).toBe('');
    expect(systemName(undefined)).toBe('');
  });
});

describe('teleport search', () => {
  const P = (id: string, name: string, group: Poi['group'], desc?: string): Poi =>
    ({ id, name, group, desc, pos: [0, 0, 0], look: [0, 0, 1], scale: 0.01 });
  const pois: Poi[] = [
    P('micro1', 'Эритроциты', 'micro', 'Красные клетки крови'),
    P('lung', 'Правое лёгкое', 'respiratory', 'Альвеолы и бронхиолы'),
    P('over', 'Обзор: всё тело', 'outside'),
    P('heart', 'Сердце: левый желудочек', 'cardio'),
    P('aorta', 'Дуга аорты', 'cardio'),
    P('trachea', 'Трахея', 'respiratory'),
    { ...P('weird', 'Странная точка', 'outside'), group: 'unknown' as Poi['group'] },
  ];

  it('normalises case and ё', () => {
    expect(normalizeSearch('ЛЁГКОЕ')).toBe('легкое');
    expect(searchTokens('  «Сердце», аорта ')).toEqual(['сердце', 'аорта']);
  });

  it('groups in menu order with unknown groups last', () => {
    const g = groupPois(pois);
    expect(g.map((s) => s.group)).toEqual(['outside', 'respiratory', 'cardio', 'micro', 'other']);
    expect(g[0].name).toBe('Снаружи');
    expect(g[g.length - 1].name).toBe('Другое');
    expect(g.reduce((n, s) => n + s.items.length, 0)).toBe(pois.length);
  });

  it('filters by name, description and group name', () => {
    const ids = (q: string) => groupPois(pois, q).flatMap((s) => s.items.map((p) => p.id));
    expect(ids('легкое')).toEqual(['lung']);
    expect(ids('альвеол')).toEqual(['lung']);
    expect(ids('серд')).toEqual(['heart', 'aorta']); // aorta matches via «Сердце и сосуды»
    expect(ids('дыхательная')).toEqual(['lung', 'trachea']);
    expect(ids('zzz')).toEqual([]);
    expect(ids('правое легкое')).toEqual(['lung']);
  });

  it('ranks name matches before description matches inside a group', () => {
    const extra = [P('a', 'Бронхиолы', 'respiratory'), P('b', 'Лёгкое', 'respiratory', 'бронх')];
    const g = groupPois(extra, 'бронх');
    expect(g[0].items.map((p) => p.id)).toEqual(['a', 'b']);
    expect(poiScore(extra[0], ['бронх'])).toBe(0);
    expect(poiScore(extra[1], ['бронх'])).toBe(2);
    expect(poiScore(extra[1], ['нет'])).toBe(-1);
  });

  it('highlights the matched fragment', () => {
    expect(highlightRange('Правое лёгкое', 'легк')).toEqual([7, 11]);
    expect(highlightRange('Трахея', '')).toBeNull();
    expect(highlightRange('Трахея', 'сердце')).toBeNull();
  });

  it('describes arrival effects', () => {
    expect(poiEffects({ ...P('x', 'x', 'outside'), xray: true, layers: { body: false, skeleton: true } }))
      .toEqual(['Включит рентген', 'Покажет: Скелет', 'Скроет: Кожа и полости']);
    expect(poiEffects(P('y', 'y', 'outside'))).toEqual([]);
    // relative to the current view: only real changes
    const all = { body: true, skeleton: true, organs: true, vessels: true, nervous: true, glass: true, muscles: true };
    const full = { ...P('z', 'z', 'outside'), xray: false, layers: { ...all, body: false } };
    expect(poiEffects(full, { layers: all, xray: false })).toEqual(['Скроет: Кожа и полости']);
    expect(poiEffects(full, { layers: { ...all, body: false }, xray: true })).toEqual(['Выключит рентген']);
  });
});

describe('help keys', () => {
  it('documents every key App.ts binds', () => {
    const src = readFileSync(fileURLToPath(new URL('../src/app/App.ts', import.meta.url)), 'utf8');
    // only the keyboard handler (other switches in App.ts are over state keys)
    const start = src.indexOf('onKey(e: KeyboardEvent)');
    expect(start).toBeGreaterThan(0);
    const end = src.indexOf('\n  }\n', start);
    const body = src.slice(start, end > start ? end : undefined);
    const codes = [...body.matchAll(/case '([A-Za-z0-9]+)'/g)].map((m) => m[1]);
    expect(codes.length).toBeGreaterThan(5);
    for (const c of codes) expect(DOCUMENTED_CODES as readonly string[]).toContain(c);
  });

  it('has non-empty columns and a 4-key start hint', () => {
    expect(FLIGHT_KEYS.length).toBeGreaterThan(5);
    expect(UI_KEYS.length).toBeGreaterThan(10);
    expect(HINT_KEYS).toHaveLength(4);
    const caps = new Set([...FLIGHT_KEYS, ...UI_KEYS].flatMap((k) => k.keys));
    for (const k of ['W', 'Q', 'E', 'T', 'Tab', 'I', 'O', 'H', 'F1', 'X', 'N', 'M', 'F', 'R', 'V', 'Backspace', 'Esc'])
      expect(caps.has(k)).toBe(true);
  });
});

describe('mini-map geometry', () => {
  const panels: Record<MapView, PanelRect> = { front: { x: 0, y: 0, w: 78, h: 178 }, side: { x: 88, y: 0, w: 62, h: 178 } };
  const inside = (p: [number, number], b: { u0: number; u1: number; v0: number; v1: number }, tol = 0.005) =>
    p[0] >= b.u0 - tol && p[0] <= b.u1 + tol && p[1] >= b.v0 - tol && p[1] <= b.v1 + tol;

  it('silhouette and organs stay inside the body bounds', () => {
    for (const v of MAP_VIEWS) {
      const body = bodyShapes(v);
      expect(body.length).toBeGreaterThan(5);
      for (const s of body) for (const p of s.pts) expect(inside(p, BODY_BOUNDS[v])).toBe(true);
      for (const s of organShapes(v)) for (const p of s.pts) expect(inside(p, BODY_BOUNDS[v])).toBe(true);
    }
    // left/right symmetric front view
    const xs = bodyShapes('front').flatMap((s) => s.pts.map((p) => p[0]));
    expect(Math.max(...xs)).toBeCloseTo(-Math.min(...xs), 6);
  });

  it('tapered limb quads touch both circles tangentially', () => {
    const [ca, cb, quad] = limbShapes([{ p: [0, 0], r: 0.05 }, { p: [0, -0.4], r: 0.03 }]);
    expect(ca.pts.length).toBeGreaterThan(8);
    expect(cb.pts.length).toBeGreaterThan(8);
    const [a1, b1] = quad.pts;
    expect(Math.hypot(a1[0], a1[1])).toBeCloseTo(0.05, 9);
    expect(Math.hypot(b1[0], b1[1] + 0.4)).toBeCloseTo(0.03, 9);
    expect(shapePath(quad)).toMatch(/^M.*Z$/);
  });

  it('whole-body window shows the full body', () => {
    const w = computeWindows('full', panels, null);
    for (const v of MAP_VIEWS) {
      const B = BODY_BOUNDS[v], P = panels[v];
      const tl = toPixels(w[v], P, [B.u0, B.v1]);
      const br = toPixels(w[v], P, [B.u1, B.v0]);
      expect(tl[0]).toBeGreaterThanOrEqual(P.x - 1e-6);
      expect(tl[1]).toBeGreaterThanOrEqual(P.y - 1e-6);
      expect(br[0]).toBeLessThanOrEqual(P.x + P.w + 1e-6);
      expect(br[1]).toBeLessThanOrEqual(P.y + P.h + 1e-6);
    }
    expect(w.front.s).toBeCloseTo(bodyFitScale(panels), 9);
  });

  it('whole-body window grows a little to keep a nearby observer on the map', () => {
    const cam = { front: [0.12, 1.66] as [number, number], side: [0.42, 1.66] as [number, number] };
    const w = computeWindows('full', panels, cam);
    const px = toPixels(w.side, panels.side, cam.side);
    expect(px[0]).toBeLessThanOrEqual(panels.side.x + panels.side.w);
    expect(w.side.s).toBeLessThan(bodyFitScale(panels));
  });

  it('close-up window follows the camera and keeps it on screen', () => {
    const cam = { front: [-0.02, 1.12] as [number, number], side: [0.06, 1.12] as [number, number] };
    const w = computeWindows('zoom', panels, cam);
    expect(w.front.s).toBeGreaterThan(bodyFitScale(panels) * 1.5);
    for (const v of MAP_VIEWS) {
      const [x, y] = toPixels(w[v], panels[v], cam[v]);
      expect(x).toBeGreaterThan(panels[v].x);
      expect(x).toBeLessThan(panels[v].x + panels[v].w);
      expect(y).toBeGreaterThan(panels[v].y);
      expect(y).toBeLessThan(panels[v].y + panels[v].h);
    }
  });

  it('traces outlines of an occupancy image: outer loops counter-clockwise, holes clockwise', () => {
    // a ring (outer radius 20, inner 8 pixels) and a separate square
    const nu = 70, nv = 50, step = 0.01, occ = new Uint8Array(nu * nv);
    for (let j = 0; j < nv; j++) for (let i = 0; i < nu; i++) {
      const r = Math.hypot(i - 24, j - 24);
      if ((r <= 20 && r >= 8) || (i >= 52 && i <= 62 && j >= 10 && j <= 20)) occ[i + nu * j] = 1;
    }
    const loops = traceOutlines(occ, nu, nv, 0, 0, step);
    expect(loops.length).toBe(3);
    const area = (l: [number, number][]) => l.reduce((a, p, k) => { const q = l[(k + 1) % l.length]; return a + (p[0] * q[1] - q[0] * p[1]) / 2; }, 0);
    const areas = loops.map(area).sort((a, b) => a - b);
    // the hole (clockwise: negative), the square, the ring's outer edge (pixel areas within a pixel's rim)
    expect(areas[0]).toBeLessThan(0);
    expect(-areas[0]).toBeGreaterThan(Math.PI * 7.5 ** 2 * step * step * 0.8);
    expect(areas[1]).toBeCloseTo(11 * 11 * step * step, 3);
    expect(areas[2]).toBeGreaterThan(Math.PI * 19.5 ** 2 * step * step * 0.95);
    // simplification keeps the outline within its tolerance with far fewer points
    const outer = loops.find((l) => area(l) === areas[2])!;
    const simple = simplifyLoop(outer, step * 0.3);
    expect(simple.length).toBeLessThan(outer.length / 2);
    expect(Math.abs(area(simple) - areas[2])).toBeLessThan(areas[2] * 0.02);
  });

  it('windows fit other body bounds (the scan\'s) too', () => {
    const bounds = { front: { u0: -0.33, u1: 0.33, v0: -0.01, v1: 1.73 }, side: { u0: -0.16, u1: 0.17, v0: -0.01, v1: 1.73 } };
    const w = computeWindows('full', panels, null, bounds);
    for (const v of MAP_VIEWS) {
      const B = bounds[v], P = panels[v];
      const tl = toPixels(w[v], P, [B.u0, B.v1]), br = toPixels(w[v], P, [B.u1, B.v0]);
      expect(tl[0]).toBeGreaterThanOrEqual(P.x - 1e-6);
      expect(tl[1]).toBeGreaterThanOrEqual(P.y - 1e-6);
      expect(br[0]).toBeLessThanOrEqual(P.x + P.w + 1e-6);
      expect(br[1]).toBeLessThanOrEqual(P.y + P.h + 1e-6);
    }
    expect(w.front.s).toBeCloseTo(bodyFitScale(panels, bounds), 9);
  });

  it('window interpolation hits both ends', () => {
    const a = { cu: 0, cv: 1, s: 100 }, b = { cu: 1, cv: 0, s: 400 };
    const s = lerpWindow(a, b, 0);
    expect(s.cu).toBe(0);
    expect(s.s).toBeCloseTo(100, 9);
    const e = lerpWindow(a, b, 1);
    expect(e.cu).toBeCloseTo(1, 9);
    expect(e.s).toBeCloseTo(400, 6);
    expect(lerpWindow(a, b, 0.5).s).toBeCloseTo(200, 6); // log-space
  });
});
