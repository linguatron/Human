/**
 * View links (#v=…) and bookmark storage: round trips, clamping, and untrusted / malicious input.
 */
import { describe, it, expect } from 'vitest';
import {
  MAX_BOOKMARKS, MAX_NAME, VIEW_BOUNDS, VIEW_MAX_SCALE, VIEW_MIN_SCALE, cleanName, decodeViewHash, encodeViewHash,
  normalizeView, parseBookmarks, parseView, serializeBookmarks, viewDirection, viewUrl, wrapDeg, yawPitchOf,
  type SavedView,
} from '../src/tours/views';
import { BookmarkStore } from '../src/tours/bookmarks';
import { LAYERS } from '../src/anatomy/types';

const ALL = Object.fromEntries(LAYERS.map((l) => [l, true])) as SavedView['layers'];
const view = (o: Partial<SavedView> = {}): SavedView => ({ pos: [0.0085, 1.584834, 0.109262], yaw: -12.3, pitch: -21.4, scale: 0.0016, layers: { ...ALL }, xray: false, ...o });

describe('view links', () => {
  it('round trip: 1 µm position, 0.1° angles, 3 significant digits of size, layers and x-ray', () => {
    const v = view({ layers: { ...ALL, body: false, glass: false }, xray: true, scale: 0.000123456 });
    const h = encodeViewHash(v);
    expect(h).toMatch(/^#v=[-0-9.e,a-f]+$/);
    expect(h.length).toBeLessThan(70);
    const d = decodeViewHash(h)!;
    expect(d).not.toBeNull();
    for (let i = 0; i < 3; i++) expect(Math.abs(d.pos[i] - v.pos[i])).toBeLessThanOrEqual(5e-7);
    expect(d.yaw).toBeCloseTo(-12.3, 6);
    expect(d.pitch).toBeCloseTo(-21.4, 6);
    expect(d.scale / v.scale).toBeCloseTo(1, 2);
    expect(d.layers).toEqual({ ...ALL, body: false, glass: false });
    expect(d.xray).toBe(true);
    // the overview, a cell-sized observer, the largest one
    for (const s of [0.25, 2, 5e-6, 1e-5, 0.0003, 0.03]) {
      const r = decodeViewHash(encodeViewHash(view({ scale: s })))!;
      expect(r.scale / s).toBeCloseTo(1, 2);
    }
    expect(encodeViewHash(view({ pos: [-0.0000001, 2, 0] }))).toContain('#v=0,2,0,');
  });

  it('bowels unlike the skin take a third digit; the views of older links show what they showed', () => {
    const flags = (v: SavedView) => encodeViewHash(v).split(',')[6];
    expect(flags(view())).toBe('3f');
    expect(flags(view({ layers: { ...ALL, organs: false, gut: false } }))).toBe('13b');
    expect(flags(view({ layers: { ...ALL, body: false, muscles: false } }))).toBe('13e');
    expect(flags(view({ layers: { ...ALL, gut: false } }))).toBe('13f');
    expect(decodeViewHash(encodeViewHash(view({ layers: { ...ALL, gut: false } })))!.layers).toEqual({ ...ALL, gut: false });
    for (const v of [{ body: false }, { organs: false }, { organs: false, gut: false }, { body: false, gut: false }]) {
      expect(decodeViewHash(encodeViewHash(view({ layers: { ...ALL, ...v } })))!.layers).toEqual({ ...ALL, ...v });
    }
    // old links: the walls of the bowels were part of the skin's layer
    expect(decodeViewHash('#v=0,1,0,0,0,0.1,3b')!.layers).toEqual({ ...ALL, organs: false });
    expect(decodeViewHash('#v=0,1,0,0,0,0.1,be')!.layers).toEqual({ ...ALL, body: false, gut: false });
    // … and so do old bookmarks
    const { gut: _, ...old } = { ...ALL, organs: false };
    expect(parseView({ ...view(), layers: old })!.layers.gut).toBe(true);
    expect(parseView({ ...view(), layers: { ...old, body: false, organs: true } })!.layers.gut).toBe(false);
  });

  it('finds v= among other hash parameters and builds full links', () => {
    const h = encodeViewHash(view());
    expect(decodeViewHash(`#debug=1&${h.slice(1)}&x=2`)).not.toBeNull();
    expect(viewUrl('https://example.test/app/?q=1#old', view())).toBe(`https://example.test/app/?q=1${h}`);
    expect(viewUrl('http://127.0.0.1:4173/', view())).toBe(`http://127.0.0.1:4173/${h}`);
  });

  it('clamps out-of-range values instead of rejecting them', () => {
    const d = decodeViewHash('#v=1e5,-7,0.1,540,120,10,7f')!;
    expect(d.pos).toEqual([VIEW_BOUNDS.max[0], VIEW_BOUNDS.min[1], 0.1]);
    expect(d.yaw).toBe(180);
    expect(d.pitch).toBe(89);
    expect(d.scale).toBe(VIEW_MAX_SCALE);
    expect(d.xray).toBe(true);
    expect(decodeViewHash('#v=0,1,0,-190,-95,1e-9,0')!).toMatchObject({ yaw: 170, pitch: -89, scale: VIEW_MIN_SCALE, xray: false });
    expect(decodeViewHash('#v=0,1,0,0,0,0.1,ff')!.xray).toBe(true); // extra bits ignored
  });

  it('ignores malformed and malicious hashes (never throws, never evaluates)', () => {
    const bad = [
      undefined, null, '', '#', '#v', '#v=', '#x=1', '#v=1,2,3', '#v=1,2,3,4,5,6,7,8', '#v=1,2,3,4,5,6',
      '#v=NaN,1,0,0,0,0.1,3f', '#v=Infinity,1,0,0,0,0.1,3f', '#v=1e999,1,0,0,0,0.1,3f', '#v=0x10,1,0,0,0,0.1,3f',
      '#v=,1,0,0,0,0.1,3f', '#v= 1,1,0,0,0,0.1,3f', '#v=1,1,0,0,0,0,3f', '#v=1,1,0,0,0,-0.1,3f', '#v=1,1,0,0,0,0.1,zz',
      '#v=1,1,0,0,0,0.1,', '#v=1,1,0,0,0,0.1,2ff', '#v=1,1,0,0,0,0.1,0ff', '#v=1,1,0,0,0,0.1,11ff', '#v=%E0%A4%A,1,0,0,0,0.1,3f', '#v=<script>alert(1)</script>',
      '#v=1,1,0,0,0,0.1,3f' + ','.repeat(500), '#v=' + '1'.repeat(300), '#v=__proto__,constructor,0,0,0,0.1,3f',
      '#v=1,1,0,0,0,0.1,3f\u0000', '#v=1;alert(1),1,0,0,0,0.1,3f', '#v=1,1,0,0,0,1e-3e5,3f', '#v=--1,1,0,0,0,0.1,3f',
    ];
    for (const h of bad) expect(decodeViewHash(h as string), String(h)).toBeNull();
    // a long legitimate-looking value inside a huge hash is refused too
    expect(decodeViewHash('#' + 'a=b&'.repeat(1000) + 'v=0,1,0,0,0,0.1,3f')).toBeNull();
    expect(decodeViewHash(42 as unknown as string)).toBeNull();
  });

  it('accepts percent-encoded links (pasted through chat apps)', () => {
    const h = encodeViewHash(view());
    expect(decodeViewHash(h.replace(/,/g, '%2C'))).toEqual(decodeViewHash(h));
  });

  it('yaw/pitch ↔ direction, angle wrapping', () => {
    for (const [y, p] of [[0, 0], [90, 10], [-135, -45], [180, 89]]) {
      const r = yawPitchOf(viewDirection(y, p));
      expect(r.pitch).toBeCloseTo(p, 9);
      if (Math.abs(p) < 89) expect(wrapDeg(r.yaw - y)).toBeCloseTo(0, 9);
    }
    expect(viewDirection(0, 0)).toEqual([-0, 0, -1]); // yaw 0 looks along −Z (FlightModel)
    expect(wrapDeg(181)).toBe(-179);
    expect(wrapDeg(-180)).toBe(180);
    expect(wrapDeg(720)).toBe(0);
    expect(yawPitchOf([0, -1, 0]).pitch).toBe(-89);
  });
});

describe('bookmarks', () => {
  it('serialise → parse round trip', () => {
    const b = { ...view(), id: 'b1', name: 'Трахея', created: 1_700_000_000_000 };
    const list = parseBookmarks(serializeBookmarks([b]));
    expect(list).toHaveLength(1);
    expect(list[0]).toMatchObject({ id: 'b1', name: 'Трахея', created: 1_700_000_000_000, xray: false });
    expect(list[0].pos[1]).toBeCloseTo(b.pos[1], 7);
    expect(list[0].scale).toBeCloseTo(0.0016, 9);
  });

  it('untrusted storage: garbage is dropped, fields validated, ids made unique, size bounded', () => {
    expect(parseBookmarks(null)).toEqual([]);
    expect(parseBookmarks('not json')).toEqual([]);
    expect(parseBookmarks('{"items": 5}')).toEqual([]);
    expect(parseBookmarks('"str"')).toEqual([]);
    expect(parseBookmarks('null')).toEqual([]);
    const good = { pos: [0, 1, 0], yaw: 0, pitch: 0, scale: 0.01 };
    const items = [
      good,
      { ...good, pos: [0, 1] },
      { ...good, pos: ['0', 1, 0] },
      { ...good, yaw: 'NaN' },
      { ...good, scale: -1 },
      { ...good, scale: 0 },
      { ...good, pos: [1e9, -1e9, 0], pitch: 400, scale: 99 },
      { ...good, id: 'same', name: 'A' },
      { ...good, id: 'same', name: 'B' },
      { ...good, id: '"><img src=x onerror=alert(1)>', name: '<b>Жирный</b>\u0000‮\nвторая  строка' },
      { ...good, layers: { body: 'no', skeleton: false, extra: true }, xray: 'yes', created: -5 },
      { ...good, name: 'я'.repeat(500) },
      7, null, 'x', [],
    ];
    const list = parseBookmarks(JSON.stringify(items));
    expect(list).toHaveLength(7);
    const ids = list.map((b) => b.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const id of ids) expect(id).toMatch(/^[a-z0-9-]{1,24}$/i);
    const clamped = list[1];
    expect(clamped.pos).toEqual([VIEW_BOUNDS.max[0], VIEW_BOUNDS.min[1], 0]);
    expect(clamped.pitch).toBe(89);
    expect(clamped.scale).toBe(VIEW_MAX_SCALE);
    expect(list[2].name).toBe('A');
    expect(list[3].name).toBe('B');
    expect(list[3].id).not.toBe('same');
    expect(list[4].name).toBe('<b>Жирный</b> вторая строка'); // text only (rendered with textContent), no control chars
    expect(list[5].layers).toEqual({ ...ALL, skeleton: false });
    expect(list[5].xray).toBe(false);
    expect(list[5].created).toBe(0);
    expect(Array.from(list[6].name)).toHaveLength(MAX_NAME);
    // prototype keys are plain data
    const proto = parseBookmarks('[{"__proto__":{"polluted":1},"pos":[0,1,0],"yaw":0,"pitch":0,"scale":0.01}]');
    expect(proto).toHaveLength(1);
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();
    // bounded
    expect(parseBookmarks(JSON.stringify(Array.from({ length: 500 }, () => good)))).toHaveLength(MAX_BOOKMARKS);
    expect(parseBookmarks('[' + '1,'.repeat(600_000) + '1]')).toEqual([]);
  });

  it('names: control characters removed, spaces collapsed, fallback for empty', () => {
    expect(cleanName('  Нос \t\n и​ горло ')).toBe('Нос и горло');
    expect(cleanName('')).toBe('Закладка');
    expect(cleanName('   ')).toBe('Закладка');
    expect(cleanName(42)).toBe('Закладка');
    expect(cleanName(undefined, 'Вид')).toBe('Вид');
  });

  it('store: add, rename, delete, persisted; external changes reloaded', () => {
    const mem = new Map<string, string>();
    const kv = { get: (k: string) => mem.get(k) ?? null, set: (k: string, v: string) => { mem.set(k, v); } };
    const s = new BookmarkStore(kv);
    expect(s.list()).toEqual([]);
    const a = s.add(view(), '  Ноздря ', 1000);
    const b = s.add(view({ xray: true }), 'Рентген', 2000);
    expect(a.name).toBe('Ноздря');
    expect(a.id).not.toBe(b.id);
    s.rename(a.id, 'Левая ноздря');
    s.rename(b.id, '   '); // empty → keeps the old name
    expect(s.list().map((x) => x.name)).toEqual(['Левая ноздря', 'Рентген']);
    const again = new BookmarkStore(kv);
    expect(again.list().map((x) => x.name)).toEqual(['Левая ноздря', 'Рентген']);
    again.remove(a.id);
    s.reload(); // another tab removed it
    expect(s.list().map((x) => x.id)).toEqual([b.id]);
    // beyond the limit the oldest go
    for (let i = 0; i < MAX_BOOKMARKS + 3; i++) s.add(view(), `n${i}`, 3000 + i);
    expect(s.list()).toHaveLength(MAX_BOOKMARKS);
    expect(s.list().at(-1)!.name).toBe(`n${MAX_BOOKMARKS + 2}`);
    // corrupt storage does not break the store
    mem.set('hv-bookmarks', '{"v":1,"items":[{"pos":"x"}]}');
    s.reload();
    expect(s.list()).toEqual([]);
  });

  it('parseView / normalizeView reject non-finite numbers', () => {
    expect(parseView({ pos: [0, 0, Infinity], yaw: 0, pitch: 0, scale: 1 })).toBeNull();
    expect(parseView({ pos: [0, 0, 0], yaw: 0, pitch: 0, scale: Number.NaN })).toBeNull();
    expect(normalizeView(view({ yaw: 450 })).yaw).toBe(90);
  });
});
