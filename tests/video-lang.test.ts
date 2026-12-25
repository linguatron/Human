/**
 * Texts of the tour videos in other languages (tools/video/lang/<lang>.json): every tour with as many stops as
 * src/data/tours.ts has, sensible lengths for the narration and the labels on screen, no Russian left, distinct file
 * names; the schedule compose.py makes of a plate (tools/video/compose.py) is checked by tests/video_compose_test.py.
 */
import { execFileSync } from 'node:child_process';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { TOURS } from '../src/data/tours';

const DIR = join(import.meta.dirname, '..', 'tools', 'video');
type Lang = { lang: string; kicker: string; thumbKicker: string; say: [string, string][]; tours: Record<string, { file: string; title: string; thumb: string; hook: string; outro: string; stops: [string, string][] }> };

describe.each(readdirSync(join(DIR, 'lang')).filter((f) => f.endsWith('.json')))('lang/%s', (f) => {
  const L = JSON.parse(readFileSync(join(DIR, 'lang', f), 'utf8')) as Lang;
  it('has every tour with all its stops', () => {
    expect(Object.keys(L.tours)).toEqual(TOURS.map((t) => t.id));
    for (const t of TOURS) {
      const stops = t.segments.reduce((n, s) => n + (s.kind === 'path' ? s.stops.length : 1), 0);
      expect(L.tours[t.id].stops.length, t.id).toBe(stops);
    }
  });
  it('has texts of a sensible length and no Russian', () => {
    expect(JSON.stringify(L)).not.toMatch(/[а-яё]/i);
    for (const [id, t] of Object.entries(L.tours)) {
      expect(t.hook.length, `${id} hook`).toBeLessThanOrEqual(180);
      expect(t.outro.length, `${id} outro`).toBeLessThanOrEqual(215);
      for (const [title, text] of t.stops) {
        expect(title.length, `${id}: ${title}`).toBeLessThanOrEqual(40);
        expect(text.length, `${id}: ${title}`).toBeGreaterThan(60);
        expect(text.length, `${id}: ${title}`).toBeLessThanOrEqual(300);
      }
    }
  });
  it('names the video files NN_name in the order of the tours', () => {
    Object.values(L.tours).forEach((t, i) => expect(t.file).toMatch(new RegExp(`^0${i + 1}_[a-z_]+$`)));
  });
});

it('compose.py: the schedule of a plate (tests/video_compose_test.py)', () => {
  expect(() => execFileSync('python3', [join(import.meta.dirname, 'video_compose_test.py')], { stdio: 'pipe' })).not.toThrow();
}, 120_000);
