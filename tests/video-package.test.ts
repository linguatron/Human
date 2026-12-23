/**
 * YouTube package of a tour video (tools/video/package-lib.ts) on a real recording (the coronary tour,
 * tests/fixtures/video/coronary.json): chapters follow YouTube's rules (00:00, ≥ 3, each ≥ 10 s, unique
 * titles with tools/video/chapters.overrides.json), subtitles fit 2 lines of 42 characters at a readable speed,
 * the title and description fit their limits.
 */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { TOURS } from '../src/data/tours';
import {
  EN, LEAVE_AFTER_S, SUB, afterTitle, chapters, chaptersText, checkChapters, checkCues, checkDescription, checkTitle, cues,
  description, formatTime, splitSentences, srt, stopTitle, tags, videoTitle, vtt, wrap, type Clip, type Pauses, type Series,
} from '../tools/video/package-lib';

const ROOT = join(import.meta.dirname, '..');
const read = <T>(...p: string[]) => JSON.parse(readFileSync(join(ROOT, ...p), 'utf8')) as T;
const FIX = read<{ meta: { title: string }; events: Clip[]; pauses: Record<number, Pauses> }>('tests', 'fixtures', 'video', 'coronary.json');
const SERIES = read<Series>('tools', 'video', 'youtube.json');
const SERIES_EN = read<Series>('tools', 'video', 'youtube.en.json');
const OVR = read<Record<string, string>>('tools', 'video', 'chapters.overrides.json');
const PROFILES = read<Record<string, Record<string, unknown>>>('tools', 'video', 'profile.json');
const LIST = read<{ id: string; file: string }[]>('tools', 'video', 'tours.json');

const clips = FIX.events;
const last = clips[clips.length - 1];
const DUR = last.t / 1000 + last.dur + LEAVE_AFTER_S + 12;
const overrides = Object.fromEntries(Object.entries(OVR).filter(([k]) => k.startsWith('coronary:')).map(([k, v]) => [Number(k.split(':')[1]), v]));

describe('chapters', () => {
  const ch = chapters(clips, DUR, overrides);
  it('start at 00:00 with the intro and give every stop its own chapter', () => {
    expect(ch).toHaveLength(6);
    expect(ch[0]).toMatchObject({ start: 0, title: 'Вступление' });
    expect(ch.slice(1).map((c) => c.stops)).toEqual([[1], [2], [3], [4], [5]]);
    expect(chaptersText(ch).split('\n')[0]).toBe('00:00 Вступление');
  });
  it('begin when the tour leaves the previous stop, never after the stop narration starts', () => {
    for (const c of ch.slice(1)) {
      const k = c.stops[0];
      expect(c.start).toBeLessThanOrEqual(clips[k].t / 1000);
      expect(c.start).toBeGreaterThanOrEqual(Math.floor(clips[k - 1].t / 1000 + clips[k - 1].dur));
    }
  });
  it('pass YouTube rules with unique titles thanks to the overrides', () => {
    expect(checkChapters(ch, DUR)).toEqual([]);
    expect(checkChapters(chapters(clips, DUR), DUR).some((p) => p.includes('repeats'))).toBe(true);
  });
  it('fold a chapter shorter than 10 s into the previous one', () => {
    const squeezed = clips.map((c, i) => (i === 3 ? { ...c, t: clips[2].t + 4000 } : c));
    const ch2 = chapters(squeezed, DUR, overrides);
    expect(ch2).toHaveLength(5);
    expect(checkChapters(ch2, DUR)).toEqual([]);
  });
  it('name the chapters of a new recording from its events: hook, stop titles, the closing line', () => {
    const v2: Clip[] = [
      { k: 0, t: 0, dur: 8.9, text: 'Куда попадает воздух после вдоха? Пролетим с ним.', kind: 'hook' },
      ...clips.slice(1).map((c, i) => ({ ...c, kind: 'stop', stop: i + 1, title: `Остановка ${i + 1}` })),
      { k: 6, t: last.t + last.dur * 1000 + 2200, dur: 10.9, text: 'Вот и весь путь.', kind: 'outro' },
    ];
    const end = v2[6].t / 1000 + 10.9 + 0.6 + 12;
    const ch = chapters(v2, end, {});
    expect(ch.map((c) => c.title)).toEqual(['Вступление', 'Остановка 1', 'Остановка 2', 'Остановка 3', 'Остановка 4', 'Остановка 5', 'Итог']);
    expect(checkChapters(ch, end)).toEqual([]);
  });
  it('a 7 s hook keeps its own chapter: the next two start a few seconds after their narration (07 «Глаз»)', () => {
    const at = [0, 7, 19, 33, 51];
    const eye: Clip[] = at.map((s, i) => ({
      k: i, t: s * 1000, dur: i ? (at[i + 1] ?? 70) - s - 1.5 : 7.1, text: `Фраза ${i}.`,
      kind: i ? 'stop' : 'hook', stop: i || undefined, title: i ? `Остановка ${i}` : undefined,
    }));
    const ch = chapters(eye, 80, {});
    expect(ch.map((c) => c.start)).toEqual([0, 10, 20, 33, 51]);
    expect(ch.map((c) => c.title)).toEqual(['Вступление', 'Остановка 1', 'Остановка 2', 'Остановка 3', 'Остановка 4']);
    expect(checkChapters(ch, 80)).toEqual([]);
  });
  it('write times as YouTube does', () => {
    expect([formatTime(0), formatTime(59.9), formatTime(61), formatTime(3725)]).toEqual(['00:00', '00:59', '01:01', '1:02:05']);
  });
});

describe('subtitles', () => {
  const cs = cues(clips, FIX.pauses);
  it('cover every word of the narration in order', () => {
    const said = clips.map((c) => splitSentences(c.text).join(' ')).join(' ');
    expect(cs.map((c) => c.text).join(' ')).toBe(said);
  });
  it('fit two lines of 42 characters, last 1–7 s and do not overlap', () => {
    expect(checkCues(cs)).toEqual([]);
    for (const c of cs) for (const l of wrap(c.text)!) expect(l.length).toBeLessThanOrEqual(SUB.maxLine);
  });
  it('stay with the voice: each cue overlaps the clip it comes from', () => {
    for (const c of cs) expect(clips.some((k) => c.start < k.t / 1000 + k.dur + 0.5 && c.end > k.t / 1000 - 0.5)).toBe(true);
  });
  it('read at 17 characters per second or less for most cues', () => {
    const fast = cs.filter((c) => c.text.length / (c.end - c.start) > SUB.maxCps + 0.01);
    expect(fast.length / cs.length).toBeLessThan(0.3);
  });
  it('are valid SRT and WebVTT', () => {
    const s = srt(cs);
    expect(s.startsWith('1\n00:00:00,000 --> ')).toBe(true);
    expect(s.split('\n\n')).toHaveLength(cs.length);
    expect(vtt(cs).startsWith('WEBVTT\n\n00:00:00.000 --> ')).toBe(true);
  });
  it('do not end a line with a preposition', () => {
    expect(wrap('Его кормят венечные артерии, начинающиеся сразу над аортальным клапаном')).toEqual(['Его кормят венечные артерии,', 'начинающиеся сразу над аортальным клапаном']);
    for (const c of cs) for (const l of wrap(c.text)!.slice(0, -1)) expect(l).not.toMatch(/\s(в|на|с|к|по|из|от|до|за|и|а|не)$/);
  });
});

describe('title, description and tags', () => {
  const ch = chapters(clips, DUR, overrides);
  const desc = description({
    id: 'coronary', n: 9, total: 9, tourTitle: FIX.meta.title, intro: afterTitle(clips[0].text), chapters: ch,
    next: { id: 'breath', n: 1, title: 'Дыхание: от ноздри до альвеол' }, sources: ['Сапин М. Р. (ред.) Анатомия человека'], series: SERIES,
  });
  it('title: the tour and the episode number, ≤ 70 characters', () => {
    const t = videoTitle(FIX.meta.title, 9);
    expect(t).toBe('Венечные артерии сердца | 3D-экскурсия №9');
    expect(checkTitle(t)).toEqual([]);
    expect(checkTitle('СЕРДЦЕ ИЗНУТРИ | 3D-экскурсия №9')).toHaveLength(1);
  });
  it('description: the point first, chapters, sources, credits, 2–3 hashtags, nothing about the voice synthesis', () => {
    expect(checkDescription(desc)).toEqual([]);
    // a written lead first, then the whole narrated intro
    expect(desc.split('\n')[0]).toBe(SERIES.tours.coronary.lead);
    expect(desc).toContain(splitSentences(afterTitle(clips[0].text)).join(' '));
    expect(desc).toContain(chaptersText(ch));
    expect(desc).toContain(SERIES.credits);
    expect(desc).not.toMatch(/SpeechKit|синтез|озвучк/i);
    // the owner's rule: a description that names the voice synthesis is a problem
    expect(checkDescription(desc + '\nОзвучка: синтез речи Yandex SpeechKit.')).toHaveLength(1);
    expect(checkDescription(desc.replace(SERIES.credits, 'Голос синтезирован нейросетью.'))).toHaveLength(1);
    expect(desc).toContain('не медицинская консультация');
    expect(desc).toContain('№1 «Дыхание: от ноздри до альвеол»');
    expect(desc).not.toMatch(/https?:\/\/\s|undefined/);
  });
  it('tags: 5–10, ≤ 500 characters', () => {
    const tg = tags(FIX.meta.title, ch, SERIES, 'coronary');
    expect(tg.length).toBeGreaterThanOrEqual(5);
    expect(tg.length).toBeLessThanOrEqual(10);
    expect(tg.join(',').length).toBeLessThanOrEqual(500);
    expect(tg[0]).toBe(SERIES.tours.coronary.tags![0]);
  });
  it('stop titles are the first sentence of each clip', () => {
    expect(stopTitle(clips[2].text)).toBe('Луковица аорты (синусы Вальсальвы)');
  });
});

describe('package configuration', () => {
  it('chapter overrides point at existing stops of existing tours', () => {
    for (const key of Object.keys(OVR)) {
      const [id, k] = key.replace(/^[a-z]{2}\//, '').split(':'); // «en/csf:1»: the English package
      const tour = TOURS.find((t) => t.id === id);
      expect(tour, key).toBeDefined();
      const stops = tour!.segments.reduce((n, s) => n + (s.kind === 'path' ? s.stops.length : s.stop ? 1 : 0), 0);
      expect(Number(k), key).toBeGreaterThanOrEqual(1);
      expect(Number(k), key).toBeLessThanOrEqual(stops);
    }
  });
  it('youtube.json (and its other languages) names every tour of the video list', () => {
    expect(Object.keys(SERIES.tours).sort()).toEqual(LIST.map((t) => t.id).sort());
    expect(Object.keys(SERIES_EN.tours).sort()).toEqual(LIST.map((t) => t.id).sort());
  });
  it('the English titles and first lines follow the rules', () => {
    LIST.forEach((t, i) => {
      const T = SERIES_EN.tours[t.id];
      expect(checkTitle(T.title!, EN), t.id).toEqual([]);
      expect(T.title, t.id).toMatch(new RegExp(` ${i + 1}$`));
      expect(T.lead!.length, t.id).toBeLessThanOrEqual(150);
    });
  });
  it('every profile has a size and frame rate; YouTube profiles have the mastering targets', () => {
    for (const [name, p] of Object.entries(PROFILES)) {
      for (const k of ['width', 'height', 'fps', ...(name.startsWith('plate-') ? ['crf', 'jpegQuality', 'lodHeight'] : ['lufsRange', 'tp'])]) expect(p[k], `${name}.${k}`).toBeDefined();
      if (p.youtube) for (const k of ['keyint', 'crf', 'preset', 'lufs', 'lra', 'limiter', 'audioBitrate', 'tailS', 'endDim', 'fadeOutS']) expect(p[k], `${name}.${k}`).toBeDefined();
      if (p.keyint) expect(p.keyint, `${name}: GOP of 0.5 s`).toBe((p.fps as number) / 2);
    }
  });
});
