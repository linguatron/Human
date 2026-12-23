/**
 * YouTube metadata of a tour video, built from the narration events the recorder saved
 * (out/video-work/<id>/events.json): chapters, Russian subtitles (SRT/VTT), title, description and tags.
 * Pure functions; package.ts runs them on the recordings, tests/video-package.test.ts on a fixture.
 * Rules: docs in reports/«Видео экскурсий для YouTube».md, R-27…R-30.
 */

/**
 * One narration clip: `t` — start in the video, ms; `dur` — length, s; `text` — «Заголовок. Текст…» for a stop.
 * Recordings since the hook/outro change also carry `kind` (hook | intro | stop | outro), the stop number and its
 * title; older ones are intro + stops in order.
 */
export interface Clip { k: number; t: number; dur: number; text: string; wav?: string; kind?: string; stop?: number; title?: string }
/** The words of one language in the texts of the package. */
export interface Words {
  intro: string;
  outro: string;
  /** Words that should not end a subtitle line. */
  sticky: Set<string>;
  quotes: [string, string];
  /** « | 3D-экскурсия №7»: the end of the video title, and the rule it is checked with. */
  number: (n: number) => string;
  numberRule: RegExp;
  series: (n: number, total: number, series: string) => string;
  whole: string;
  next: (n: number, title: string) => string;
  app: string;
  chapters: string;
  sources: string;
}
export const RU: Words = {
  intro: 'Вступление', outro: 'Итог', quotes: ['«', '»'],
  sticky: new Set('в во на с со к ко о об обо у и а но да не ни по из от до за под над при для без через между что как или же ли бы то'.split(' ')),
  number: (n) => ` | 3D-экскурсия №${n}`, numberRule: /№\d+$/,
  series: (n, total, series) => `3D-экскурсия №${n} из ${total} серии «${series}»: полёт камеры по анатомической 3D-модели тела с остановками у структур.`,
  whole: 'Вся серия', next: (n, title) => `Следующая экскурсия: №${n} «${title}»`, app: 'Пройдите маршрут сами в интерактивном атласе',
  chapters: 'Главы', sources: 'Источники',
};
export const EN: Words = {
  intro: 'Introduction', outro: 'Summary', quotes: ['“', '”'],
  sticky: new Set('a an the of in on at to and or but by for from with into onto over under through between as is are its it this that we our your their so if when where which who than not no'.split(' ')),
  number: (n) => ` | 3D Anatomy Tour ${n}`, numberRule: / 3D Anatomy Tour \d+$/,
  series: (n, total, series) => `Tour ${n} of ${total} in the series “${series}”: a camera flight through an anatomical 3D model of the body, with stops at its structures.`,
  whole: 'Full series', next: (n, title) => `Next tour: ${n}. ${title}`, app: 'Fly the route yourself in the interactive atlas',
  chapters: 'Chapters', sources: 'References',
};
export const WORDS: Record<string, Words> = { ru: RU, en: EN };
export const OUTRO_CHAPTER = RU.outro;
export interface Chapter { start: number; title: string; stops: number[] }
export interface Cue { start: number; end: number; text: string }
/** Pauses inside a clip [from, to], s from the clip start (silencedetect), including leading/trailing silence. */
export type Pauses = [number, number][];

/** The tour leaves a stop 0.3 s after its clip plus the 1.5 s dwell of the app (player.ts leaveStop); compose.py AFTER_CLIP. */
export const LEAVE_AFTER_S = 1.8;
export const CHAPTER_MIN_S = 10;
export const CHAPTER_MIN_FRAC = 0.02;
/**
 * How late a chapter may start after its narration began when the chapter before it is too short and the next one
 * has to move later as well (07 «Глаз», 2026-12-20: a 7 s hook, the iris from 7 s to 19 s).
 */
export const CHAPTER_LATE_S = 4;
/**
 * Subtitle rules (Netflix Russian timed text guide): ≤ 42 characters a line, ≤ 2 lines, 1–7 s, a 2-frame gap.
 * Reading speed: cues aim at 17 characters/s, but the captions are verbatim and the synthesised voice reads
 * some sentences at 18–21, so only more than 21 (maxCpsHard) is a problem: a slower cue would lag the voice.
 */
export const SUB = { maxLine: 42, maxLines: 2, maxCps: 17, maxCpsHard: 21, minS: 1, maxS: 7, gapS: 2 / 30 };
/** How long a short cue may delay the next one, s. */
export const BORROW_S = 0.5;
/** How much earlier than its speech a fast cue may appear (into the preceding pause), s. */
export const LEAD_S = 0.4;
/** Pieces of a split sentence are kept longer than this when possible: a shorter one flashes by. */
export const SHORT_CHARS = 24;
/** How far the boundary between two cues may leave the speech to even out their reading speeds, s. */
export const SHIFT_S = 0.6;
/** How far a sentence boundary may be from its character-share estimate to snap to a detected pause, s. */
export const SNAP_S = 0.6;
/** silencedetect settings that find the pauses between synthesised sentences (and some at commas). */
export const SILENCE = 'silencedetect=noise=-32dB:d=0.12';
export const TITLE_MAX = 70;
export const DESCRIPTION_MAX = 5000;
export const FIRST_LINE_MAX = 150;
export const TAGS_MAX_CHARS = 500;

/** The stop title is the first sentence of its clip («Заголовок. Текст…»). */
export function stopTitle(text: string): string {
  const i = text.indexOf('. ');
  return (i > 0 ? text.slice(0, i) : text).replace(/\.$/, '').trim();
}

/** Text after the title (the intro clip is «Название экскурсии. Вступление…»). */
export function afterTitle(text: string): string {
  const i = text.indexOf('. ');
  return i > 0 ? text.slice(i + 2).trim() : text;
}

/** Screen typography: «ёлочки» (or the quotes of the language), em dash, ellipsis, no double spaces. */
export function typo(s: string, w: Words = RU): string {
  return s
    .replace(/\.\.\./g, '…')
    .replace(/ - /g, ' — ')
    .replace(/"([^"]*)"/g, `${w.quotes[0]}$1${w.quotes[1]}`)
    .replace(/\s+/g, ' ')
    .trim();
}

/** Sentences of a narration text (a capital, digit, quote or bracket starts a new one). */
export function splitSentences(text: string, w: Words = RU): string[] {
  return typo(text, w)
    .split(/(?<=[.!?…])\s+(?=[«“"(]?[А-ЯЁA-Z0-9IVX])/u)
    .map((s) => s.trim())
    .filter(Boolean);
}

/** m:ss / mm:ss / h:mm:ss as YouTube writes chapter times (floor to whole seconds). */
export function formatTime(s: number): string {
  const t = Math.max(0, Math.floor(s + 1e-6));
  const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), sec = t % 60;
  const p = (n: number) => String(n).padStart(2, '0');
  return h ? `${h}:${p(m)}:${p(sec)}` : `${p(m)}:${p(sec)}`;
}

/**
 * Chapters: 00:00 — the intro, then one per stop from the moment the tour leaves the previous one. Chapters
 * shorter than 10 s or 2 % of the video join the previous one; titles come from `overrides` (stop number →
 * title) or the clip.
 */
export function chapters(clips: Clip[], duration: number, overrides: Record<number, string> = {}, w: Words = RU): Chapter[] {
  const list: Chapter[] = [{ start: 0, title: w.intro, stops: [0] }];
  for (let i = 1; i < clips.length; i++) {
    const prev = clips[i - 1], c = clips[i];
    const start = Math.floor(Math.min(c.t / 1000, prev.t / 1000 + prev.dur + LEAVE_AFTER_S));
    const n = c.stop ?? i;
    const title = c.kind === 'outro' ? w.outro : overrides[n] ?? c.title ?? stopTitle(c.text);
    list.push({ start, title, stops: [n] });
  }
  const min = Math.max(CHAPTER_MIN_S, CHAPTER_MIN_FRAC * duration);
  // a chapter that would leave the one before it too short starts a little later (≤ a few seconds after its
  // narration began) when it stays long enough itself: a short opening line (≈ 9 s) keeps its own chapter.
  // When it would not, it may still move if the next chapter can follow it within CHAPTER_LATE_S of its own
  // narration (the next pass moves that one).
  const said = list.map((c) => c.start);
  for (let i = 1; i < list.length; i++) {
    const want = list[i - 1].start + Math.ceil(min);
    if (list[i].start >= want) continue;
    const end = i + 1 < list.length ? list[i + 1].start : duration;
    const endLate = i + 1 < list.length ? Math.max(end, said[i + 1] + CHAPTER_LATE_S) : duration;
    if (end - want >= min || (want - said[i] <= CHAPTER_LATE_S && endLate - want >= min)) list[i].start = want;
  }
  const out: Chapter[] = [];
  for (let i = 0; i < list.length; i++) {
    const c = list[i];
    const end = i + 1 < list.length ? list[i + 1].start : duration;
    if (out.length && (end - c.start < min || c.start <= out[out.length - 1].start)) {
      const last = out[out.length - 1];
      last.title = last.stops[0] === 0 ? last.title : `${last.title} · ${c.title}`;
      last.stops.push(...c.stops);
    } else out.push({ ...c, stops: [...c.stops] });
  }
  // the last chapter may itself be too short: fold it into the one before
  while (out.length > 1 && duration - out[out.length - 1].start < min) {
    const c = out.pop()!, last = out[out.length - 1];
    last.title = `${last.title} · ${c.title}`;
    last.stops.push(...c.stops);
  }
  return out;
}

export function chaptersText(ch: Chapter[]): string {
  return ch.map((c) => `${formatTime(c.start)} ${c.title}`).join('\n');
}

/** Problems of a chapter list against YouTube's rules (00:00 first, ≥ 3, each ≥ 10 s and 2 %, unique titles). */
export function checkChapters(ch: Chapter[], duration: number): string[] {
  const p: string[] = [];
  if (!ch.length || ch[0].start !== 0) p.push('first chapter is not 00:00');
  if (ch.length < 3) p.push(`only ${ch.length} chapters`);
  const min = Math.max(CHAPTER_MIN_S, CHAPTER_MIN_FRAC * duration);
  ch.forEach((c, i) => {
    const end = i + 1 < ch.length ? ch[i + 1].start : duration;
    if (end - c.start < min) p.push(`chapter «${c.title}» lasts ${(end - c.start).toFixed(1)} s`);
  });
  const seen = new Set<string>();
  for (const c of ch) {
    if (seen.has(c.title)) p.push(`chapter title «${c.title}» repeats`);
    seen.add(c.title);
  }
  return p;
}

/** Wrap a cue into lines of ≤ maxLine characters, at most maxLines, balanced (bottom line not shorter). */
export function wrap(text: string, maxLine = SUB.maxLine, maxLines = SUB.maxLines, w: Words = RU): string[] | null {
  if (text.length <= maxLine) return [text];
  if (maxLines < 2) return null;
  const words = text.split(' ');
  let best: { lines: string[]; score: number } | null = null;
  for (let i = 1; i < words.length; i++) {
    const a = words.slice(0, i).join(' '), b = words.slice(i).join(' ');
    if (a.length > maxLine || b.length > maxLine) continue;
    let score = Math.abs(a.length - b.length);
    if (b.length < a.length) score += 4; // pyramid: the bottom line is the longer one
    if (/[.!?…]$/.test(a)) score -= 40; // a stop title on its own line
    else if (/[,;:—–]$/.test(a) || /^[—–]/.test(b)) score -= 12; // break after punctuation
    if (w.sticky.has(words[i - 1].toLowerCase())) score += 30; // no «в / сердце»
    if (!best || score < best.score) best = { lines: [a, b], score };
  }
  return best ? best.lines : null;
}

/** Split a too-long piece of text in two near its middle, at punctuation when possible. */
function halve(text: string, w: Words): [string, string] {
  const words = text.split(' ');
  let best = -1, bestScore = Infinity;
  const total = text.length;
  let pos = 0;
  for (let i = 0; i < words.length - 1; i++) {
    pos += words[i].length + 1;
    let score = Math.abs(pos - total / 2);
    if (/[,;:]$/.test(words[i]) || /^[—–]/.test(words[i + 1])) score -= total / 6;
    if (w.sticky.has(words[i].toLowerCase())) score += total;
    if (Math.min(pos - 1, total - pos) < SHORT_CHARS) score += total / 4; // no «In its fatty tissue,» for 0.9 s
    if (score < bestScore) { bestScore = score; best = i; }
  }
  return [words.slice(0, best + 1).join(' '), words.slice(best + 1).join(' ')];
}

/** Sentence spans inside a clip: aligned to its pauses when there are enough, else by character share. */
export function sentenceSpans(sentences: string[], dur: number, pauses: Pauses = []): [number, number][] {
  const lead = pauses.find((p) => p[0] <= 0.02)?.[1] ?? 0;
  const tail = pauses.find((p) => p[1] >= dur - 0.02)?.[0] ?? dur;
  const inner = pauses.filter((p) => p[0] > lead + 0.05 && p[1] < tail - 0.05);
  const chars = sentences.map((s) => s.length + 1);
  // boundaries one by one: estimate by the character share of what is left after the previous boundary,
  // then snap to the nearest pause within SNAP_S (synthesis leaves a ≈ 0.2–0.5 s pause after a sentence)
  const cuts: [number, number][] = [];
  let from = 0, pos = lead;
  for (let i = 0; i < sentences.length - 1; i++) {
    const left = chars.slice(i).reduce((a, b) => a + b, 0);
    const e = pos + (chars[i] / left) * (tail - pos);
    let pick = -1;
    for (let j = from; j < inner.length; j++) {
      const mid = (inner[j][0] + inner[j][1]) / 2;
      if (mid <= pos) continue;
      if (pick < 0 || Math.abs(mid - e) < Math.abs((inner[pick][0] + inner[pick][1]) / 2 - e)) pick = j;
    }
    if (pick >= 0 && Math.abs((inner[pick][0] + inner[pick][1]) / 2 - e) <= SNAP_S) {
      cuts.push(inner[pick]);
      from = pick + 1;
    } else cuts.push([e, e]);
    pos = cuts[i][1];
  }
  const spans: [number, number][] = [];
  let s0 = lead;
  for (let i = 0; i < sentences.length; i++) {
    const s1 = i < cuts.length ? cuts[i][0] : tail;
    spans.push([s0, Math.max(s0 + 0.1, s1)]);
    if (i < cuts.length) s0 = cuts[i][1];
  }
  return spans;
}

/**
 * Subtitle cues of the narration: each sentence (or a merge of short ones) becomes a cue that wraps into
 * ≤ 2 lines of ≤ 42 characters and lasts ≤ 7 s; longer ones split at punctuation. Times follow the speech;
 * a cue may run on into the following silence to stay readable (≤ 17 characters per second, ≥ 1 s).
 */
export function cues(clips: Clip[], pauses: Record<number, Pauses> = {}, w: Words = RU): Cue[] {
  const raw: Cue[] = [];
  for (const c of clips) {
    const sents = splitSentences(c.text, w);
    const spans = sentenceSpans(sents, c.dur, pauses[c.k] ?? []);
    const t0 = c.t / 1000;
    const abs = (pauses[c.k] ?? []).map(([x, y]) => [t0 + x, t0 + y] as [number, number]);
    // pieces: sentences, then halves of the ones that do not fit (split at a pause near the estimate)
    const pieces: Cue[] = [];
    const push = (text: string, a: number, b: number) => {
      const lines = wrap(text);
      if ((lines && b - a <= SUB.maxS) || text.split(' ').length < 2) { pieces.push({ start: a, end: b, text }); return; }
      const [x, y] = halve(text, w);
      const m = a + ((b - a) * (x.length + 1)) / (text.length + 1);
      const near = abs.filter(([p, q]) => p > a + 0.3 && q < b - 0.3 && Math.abs((p + q) / 2 - m) <= SNAP_S)
        .sort((u, v) => Math.abs((u[0] + u[1]) / 2 - m) - Math.abs((v[0] + v[1]) / 2 - m))[0];
      push(x, a, near ? near[0] : m);
      push(y, near ? near[1] : m, b);
    };
    sents.forEach((s, i) => push(s, t0 + spans[i][0], t0 + spans[i][1]));
    // merge short neighbours while the result still fits
    for (const p of pieces) {
      const last = raw[raw.length - 1];
      const joined = last ? `${last.text} ${p.text}` : '';
      const lastShort = last && (last.end - last.start < 1.6 || last.text.length < 24);
      if (last && last.end > t0 - 0.01 && lastShort && wrap(joined) && p.end - last.start <= SUB.maxS &&
          joined.length / (p.end - last.start) <= (last.end - last.start < SUB.minS ? SUB.maxCpsHard : SUB.maxCps)) {
        last.text = joined;
        last.end = p.end;
      } else raw.push({ ...p });
    }
  }
  // readability: stretch into the following silence, keep a 2-frame gap; a cue that is still too short or too
  // fast (a lone stop title) may delay the next one by up to BORROW_S when that one stays readable
  for (let i = 0; i < raw.length; i++) {
    const c = raw[i], nx = raw[i + 1], pv = raw[i - 1];
    const need = Math.max(SUB.minS, c.text.length / SUB.maxCps);
    if (c.end - c.start < need) c.start = Math.max(pv ? pv.end + SUB.gapS : 0, c.start - Math.min(LEAD_S, need - (c.end - c.start)));
    const want = Math.min(Math.max(c.start + SUB.minS, c.start + c.text.length / SUB.maxCps, c.end), c.start + SUB.maxS);
    if (nx && want + SUB.gapS > nx.start) {
      const ns = Math.min(want + SUB.gapS, nx.start + BORROW_S);
      if (ns > nx.start && nx.end - ns >= SUB.minS && nx.text.length / (nx.end - ns) <= SUB.maxCpsHard) nx.start = ns;
    }
    c.end = Math.min(Math.max(c.end, want), (nx ? nx.start : Infinity) - SUB.gapS);
  }
  // a cue that is still too short or too fast shares the time of a neighbour that follows without a pause
  const bad = (c: Cue) => c.end - c.start < SUB.minS || c.text.length / (c.end - c.start) > SUB.maxCpsHard;
  const speech = raw.map((c) => c.end);
  for (let n = 0; n < 4 * raw.length; n++) {
    const k = n % (2 * raw.length), i = k < raw.length ? k : 2 * raw.length - 1 - k; // there and back, twice
    if (!i) continue;
    const a = raw[i - 1], b = raw[i];
    if (!(bad(a) || bad(b)) || b.start - a.end > SUB.gapS + 0.01) continue;
    const all = b.end - a.start - SUB.gapS;
    const even = (all * a.text.length) / (a.text.length + b.text.length);
    const want = a.start + Math.min(Math.max(even, SUB.minS), all - SUB.minS);
    a.end = Math.min(Math.max(want, speech[i - 1] - SHIFT_S), speech[i - 1] + SHIFT_S);
    b.start = a.end + SUB.gapS;
  }
  return raw;
}

/** Problems of subtitle cues: line length, line count, duration, reading speed, overlap. */
export function checkCues(cs: Cue[]): string[] {
  const p: string[] = [];
  cs.forEach((c, i) => {
    const lines = wrap(c.text);
    const id = `cue ${i + 1} «${c.text.slice(0, 30)}…»`;
    if (!lines) p.push(`${id}: does not fit ${SUB.maxLines} lines of ${SUB.maxLine}`);
    const d = c.end - c.start;
    if (d < SUB.minS - 1e-6 || d > SUB.maxS + 1e-6) p.push(`${id}: lasts ${d.toFixed(2)} s`);
    if (c.text.length / d > SUB.maxCpsHard + 1e-6) p.push(`${id}: ${(c.text.length / d).toFixed(1)} chars/s`);
    if (i && c.start < cs[i - 1].end + SUB.gapS - 1e-6) p.push(`${id}: less than 2 frames after the previous cue`);
  });
  return p;
}

const stamp = (s: number, sep: string) => {
  const ms = Math.round(s * 1000);
  const p = (n: number, w = 2) => String(n).padStart(w, '0');
  return `${p(Math.floor(ms / 3600000))}:${p(Math.floor(ms / 60000) % 60)}:${p(Math.floor(ms / 1000) % 60)}${sep}${p(ms % 1000, 3)}`;
};

export function srt(cs: Cue[], w: Words = RU): string {
  return cs.map((c, i) => `${i + 1}\n${stamp(c.start, ',')} --> ${stamp(c.end, ',')}\n${(wrap(c.text, SUB.maxLine, SUB.maxLines, w) ?? [c.text]).join('\n')}\n`).join('\n');
}

export function vtt(cs: Cue[], w: Words = RU): string {
  return 'WEBVTT\n\n' + cs.map((c) => `${stamp(c.start, '.')} --> ${stamp(c.end, '.')}\n${(wrap(c.text, SUB.maxLine, SUB.maxLines, w) ?? [c.text]).join('\n')}\n`).join('\n');
}

/** «Название экскурсии | 3D-экскурсия №N» (R-29). */
export function videoTitle(tourTitle: string, n: number, override?: string, w: Words = RU): string {
  return override ?? tourTitle + w.number(n);
}

export function checkTitle(t: string, w: Words = RU): string[] {
  const p: string[] = [];
  if (t.length > TITLE_MAX) p.push(`title is ${t.length} characters (> ${TITLE_MAX})`);
  const caps = t.match(/(?<!\p{L})\p{Lu}{4,}(?!\p{L})/gu)?.filter((w) => !/^[IVXLC]+$/.test(w));
  if (caps?.length) p.push(`title has all-caps words: ${caps.join(', ')}`);
  if (!w.numberRule.test(t)) p.push('title does not end with the episode number');
  return p;
}

export interface Series {
  series: string;
  hashtags: string[];
  tags: string[];
  playlistUrl?: string;
  appUrl?: string;
  /** Authorship line. Never name the voice synthesis here or anywhere in the description (owner, 2026-12-16). */
  credits: string;
  disclaimer: string;
  corrections: string;
  /**
   * Per tour: `title` — the video title instead of «<tour title> | 3D-экскурсия №N»; `lead` — the first line of the
   * description (≤ 150 characters: a question and the key terms people search for), then the whole narrated intro
   * (or `about` instead of it); `tags` — search phrases that go before the structure names.
   */
  tours: Record<string, { hashtag?: string; url?: string; title?: string; lead?: string; about?: string; tags?: string[] }>;
}

export interface DescriptionInput {
  id: string;
  n: number;
  total: number;
  tourTitle: string;
  intro: string;
  chapters: Chapter[];
  next: { id: string; title: string; n: number };
  sources: string[];
  series: Series;
}

const cut = (s: string, max: number) => (s.length <= max ? s : s.slice(0, s.lastIndexOf(' ', max - 1)).replace(/[,;:—–\s]+$/, '') + '…');

/** The video description (R-30): the point first, links, chapters, structures, sources, credits and disclaimer. */
export function description(d: DescriptionInput, w: Words = RU): string {
  const S = d.series, T = S.tours[d.id] ?? {};
  const intro = splitSentences(T.about ?? d.intro, w);
  // a written lead keeps the whole intro below it; without one the intro's first sentence leads
  const first = T.lead ? T.lead : cut(intro[0] ?? d.tourTitle, FIRST_LINE_MAX);
  const rest = (T.lead ? intro : intro.slice(1)).join(' ');
  const nextUrl = S.tours[d.next.id]?.url;
  const lines = [
    first,
    ...(rest ? ['', rest] : []),
    '',
    w.series(d.n, d.total, S.series),
    ...(S.playlistUrl ? [`▶ ${w.whole}: ${S.playlistUrl}`] : []),
    `▶ ${w.next(d.next.n, d.next.title)}${nextUrl ? ` — ${nextUrl}` : ''}`,
    ...(S.appUrl ? [`▶ ${w.app}: ${S.appUrl}`] : []),
    '',
    w.chapters,
    chaptersText(d.chapters),
    ...(d.sources.length ? ['', w.sources, ...d.sources.map((s) => `— ${s}`)] : []),
    '',
    S.credits,
    S.disclaimer,
    S.corrections,
    '',
    hashtags(d.id, S).join(' '),
  ];
  return lines.join('\n');
}

export function hashtags(id: string, S: Series): string[] {
  return [...new Set([...S.hashtags, ...(S.tours[id]?.hashtag ? [S.tours[id].hashtag!] : [])])].slice(0, 3);
}

/** Mentions of how the narration was made: not allowed in a description (owner, 2026-12-16). */
export const VOICE_NOTE = /SpeechKit|синтез\S*\s+(реч|голос)|(голос|реч)\S*\s+синтез|озвучк|text[- ]to[- ]speech|\bTTS\b|synthe\S*\s+(speech|voice)|(AI|generated|cloned)\s+(voice|narrat)|VoxCPM/i;

export function checkDescription(text: string): string[] {
  const p: string[] = [];
  if (text.length > DESCRIPTION_MAX) p.push(`description is ${text.length} characters (> ${DESCRIPTION_MAX})`);
  const first = text.split('\n')[0];
  if (first.length > FIRST_LINE_MAX) p.push(`first line is ${first.length} characters (> ${FIRST_LINE_MAX})`);
  const tags = text.match(/(^|\s)#[\p{L}\p{N}_]+/gu) ?? [];
  if (tags.length < 2 || tags.length > 3) p.push(`${tags.length} hashtags (want 2–3)`);
  if (/[<>]/.test(text)) p.push('description has < or > (YouTube rejects them)');
  // the owner's rule (2026-12-16): descriptions never say how the narration was made
  if (VOICE_NOTE.test(text)) p.push('description names the voice synthesis (the owner asked never to state it)');
  return p;
}

/** 5–10 tags, ≤ 500 characters in all: the tour's search phrases, the series, the tour and its structures. */
export function tags(tourTitle: string, ch: Chapter[], S: Series, id = ''): string[] {
  const out: string[] = [];
  const add = (t: string) => {
    const s = t.replace(/[<>,]/g, '').trim();
    if (s && !out.some((o) => o.toLowerCase() === s.toLowerCase()) && out.join(',').length + s.length + 1 <= TAGS_MAX_CHARS && out.length < 10) out.push(s);
  };
  (S.tours[id]?.tags ?? []).forEach(add);
  add(S.series);
  S.tags.forEach(add);
  add(tourTitle.split(':')[0]);
  ch.slice(1).flatMap((c) => c.title.split(' · ')).forEach((t) => add(t.replace(/\s*\(.*?\)\s*/g, ' ').trim()));
  return out;
}
