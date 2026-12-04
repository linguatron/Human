/**
 * UI helpers of the tours / bookmarks panels and the key reference for tours.
 */
import { describe, it, expect } from 'vitest';
import { formatDay, formatDuration } from '../src/ui/format';
import { DOCUMENTED_CODES, TOUR_KEYS, UI_KEYS } from '../src/ui/keys';
import { TOURS } from '../src/data/tours';
import { SYSTEM_NAMES } from '../src/anatomy/types';

const N = '\u00a0';

describe('tours UI helpers', () => {
  it('formats tour durations', () => {
    expect(formatDuration(40)).toBe(`40${N}с`);
    expect(formatDuration(2)).toBe(`5${N}с`);
    expect(formatDuration(89)).toBe(`90${N}с`);
    expect(formatDuration(150)).toBe(`3${N}мин`);
    expect(formatDuration(3700)).toBe(`1${N}ч 02${N}мин`);
    expect(formatDuration(Number.NaN)).toBe('—');
    expect(formatDuration(-1)).toBe('—');
  });

  it('formats bookmark dates', () => {
    const now = new Date(2026, 11, 4, 12).getTime();
    expect(formatDay(new Date(2026, 11, 4).getTime(), now)).toBe(`4${N}дек.`);
    expect(formatDay(new Date(2025, 4, 9).getTime(), now)).toBe(`9${N}мая 2025`);
    expect(formatDay(0, now)).toBe('');
    expect(formatDay(Number.NaN, now)).toBe('');
  });

  it('documents the tour / bookmark keys', () => {
    for (const c of ['KeyG', 'KeyB', 'KeyL', 'KeyP', 'ArrowRight', 'BracketLeft', 'BracketRight']) {
      expect(DOCUMENTED_CODES as readonly string[]).toContain(c);
    }
    const caps = new Set([...UI_KEYS, ...TOUR_KEYS].flatMap((k) => k.keys));
    for (const k of ['G', 'B', 'L', 'P', '→', '[', ']', 'Esc']) expect(caps.has(k)).toBe(true);
  });

  it('tour texts: Russian, sentence-cased, no Latin look-alike letters in titles', () => {
    for (const t of TOURS) {
      expect(SYSTEM_NAMES[t.system]).toBeTruthy();
      expect(t.title).toMatch(/^[А-ЯЁ]/);
      expect(t.intro.length).toBeGreaterThan(80);
      expect(t.title).not.toMatch(/[A-Za-z]/);
      for (const seg of t.segments) {
        const stops = seg.kind === 'path' ? seg.stops : seg.stop ? [seg.stop] : [];
        for (const s of stops) {
          expect(s.text).toMatch(/^[А-ЯЁIVX]/); // sentence case (Roman numerals: «III желудочек»)
          expect(s.text).toMatch(/[.!?»)]$/);
          expect(s.text).not.toMatch(/\s{2}|\s[,.]/);
        }
      }
    }
  });
});
