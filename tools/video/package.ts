/**
 * YouTube package of the tour videos of one language: for every tour writes into OUT/<NN_name>/ the video (a hard link),
 * the chapters, subtitles, title, description, tags, the thumbnail and a checklist of the manual steps in Studio, from
 * the narration events compose.py saved (out/video-work/<lang>/<id>/events.json).
 *
 *   npx tsx tools/video/package.ts [ids|all] --lang en [--out out/youtube/en] [--thumbs]
 *
 * The texts of the package come from youtube.json (Russian) or youtube.<lang>.json; the package goes to out/youtube
 * (Russian) or out/youtube/<lang>. A thumbnail is drawn over the clean picture tools/video/thumbs/<id>.jpg
 * when the package has none yet (--thumbs: again).
 *
 * Exit code 1 when a chapter list, subtitle file, title or description breaks the rules (package-lib.ts).
 */
import { spawnSync } from 'node:child_process';
import { copyFileSync, existsSync, linkSync, mkdirSync, readFileSync, statSync, unlinkSync, writeFileSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import {
  LEAVE_AFTER_S, SILENCE, afterTitle, chapters, chaptersText, checkChapters, checkCues, checkDescription, checkTitle, cues,
  WORDS, description, srt, tags, videoTitle, vtt, type Clip, type Pauses, type Series,
} from './package-lib';
import { TOURS } from '../../src/data/tours';

const HERE = import.meta.dirname;
const ROOT = resolve(HERE, '..', '..');
const read = <T>(f: string): T => JSON.parse(readFileSync(f, 'utf8')) as T;

const argv = process.argv.slice(2);
const opt = (name: string, def: string) => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv.splice(i, 2)[1] : def;
};
const THUMBS = argv.includes('--thumbs') && !!argv.splice(argv.indexOf('--thumbs'), 1);
const L = opt('lang', 'ru'), W = WORDS[L];
if (!W) throw new Error(`no words for «${L}» in package-lib.ts`);
const WORK = join(ROOT, 'out', 'video-work', L), VIDEO_DIR = join(ROOT, 'out', `videos-${L}`);
const OUT = resolve(opt('out', join(ROOT, 'out', 'youtube', L === 'ru' ? '' : L)));
const PROFILE_NAME = 'yt-v3-1440p60';
// the texts of the language with its file names, titles and thumbnail words (Russian: what compose.py took from the app)
const TEXTS = read<{ thumbKicker: string; tours: Record<string, { file: string; title: string; thumb: string }> }>(
  L === 'ru' ? join(ROOT, 'out', 'video-work', 'ru.json') : join(HERE, 'lang', `${L}.json`));
const LIST = read<{ id: string }[]>(join(HERE, 'tours.json')).map((t) => ({ id: t.id, file: TEXTS.tours[t.id].file }));
const PROFILE = read<Record<string, { tailS?: number; width: number; height: number; fps: number }>>(join(HERE, 'profile.json'))[PROFILE_NAME];
if (!PROFILE) throw new Error(`no profile ${PROFILE_NAME} in tools/video/profile.json`);
const SERIES = read<Series>(join(HERE, L === 'ru' ? 'youtube.json' : `youtube.${L}.json`));
const SOURCES = read<Record<string, string[] | boolean | string>>(join(HERE, 'sources.json'));
const OVERRIDES = read<Record<string, string>>(join(HERE, 'chapters.overrides.json'));

const want = (argv[0] ?? 'all') === 'all' ? LIST.map((t) => t.id) : argv[0].split(',');
for (const id of want) if (!LIST.some((t) => t.id === id)) throw new Error(`unknown tour ${id} (tools/video/tours.json)`);

function duration(f: string): number {
  const r = spawnSync('ffprobe', ['-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', f], { encoding: 'utf8' });
  return parseFloat(r.stdout);
}

/** Silences inside a narration clip (pauses between the synthesised sentences, ≈ 0.45 s). */
function pauses(f: string, dur: number): Pauses {
  const r = spawnSync('ffmpeg', ['-hide_banner', '-nostats', '-i', f, '-af', SILENCE, '-f', 'null', '-'], { encoding: 'utf8' });
  const out: Pauses = [];
  let start: number | null = null;
  for (const line of r.stderr.split('\n')) {
    const a = /silence_start: (-?[\d.]+)/.exec(line);
    if (a) start = Math.max(0, parseFloat(a[1]));
    const b = /silence_end: ([\d.]+)/.exec(line);
    if (b && start !== null) { out.push([start, parseFloat(b[1])]); start = null; }
  }
  if (start !== null) out.push([start, dur]);
  return out;
}

const LANG_NAME = ({ ru: ['русский', 'Русский'], en: ['английский', 'Английский'] } as Record<string, [string, string]>)[L] ?? [L, L];
const mmss = (s: number) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}`;
let bad = 0;
for (const id of want) {
  const i = LIST.findIndex((t) => t.id === id);
  const name = LIST[i].file;
  const evFile = join(WORK, id, 'events.json');
  if (!existsSync(evFile)) { console.log(`${id}: no ${evFile}`); bad++; continue; }
  const clips = read<Clip[]>(evFile);
  const meta = read<{ title: string }>(join(WORK, id, 'meta.json'));
  const dir = join(OUT, name);
  mkdirSync(dir, { recursive: true });
  const video = join(dir, `${name}.mp4`);
  const src = join(VIDEO_DIR, `${name}.mp4`);
  if (!existsSync(src)) { console.log(`${id}: no ${src}`); bad++; continue; }
  place(src, video);
  if (THUMBS || !existsSync(join(dir, 'thumbnail.jpg'))) thumbArt(id, i + 1, dir);
  const dur = duration(video);

  const overrides: Record<number, string> = {};
  for (const [k, v] of Object.entries(OVERRIDES)) if (k.startsWith(L === 'ru' ? `${id}:` : `${L}/${id}:`)) overrides[Number(k.split(':')[1])] = v;
  const ch = chapters(clips, dur, overrides, W);
  const cs = cues(clips, Object.fromEntries(clips.map((c) => [c.k, c.wav ? pauses(c.wav, c.dur) : []])), W);
  const n = i + 1, nextT = LIST[(i + 1) % LIST.length];
  // the next episode by its YouTube title without « | 3D-экскурсия №N», else the tour's own title
  const nextTitle = SERIES.tours[nextT.id]?.title?.replace(/\s*\|[^|]*$/, '') ?? TEXTS.tours[nextT.id].title;
  const next = { id: nextT.id, n: ((i + 1) % LIST.length) + 1, title: nextTitle };
  const title = videoTitle(meta.title, n, SERIES.tours[id]?.title, W);
  const own = L === 'ru' ? '' : `${L}/`;
  const refs = [...((SOURCES[`${own}common`] as string[]) ?? []), ...((SOURCES[own + id] as string[]) ?? [])];
  const desc = description({ id, n, total: LIST.length, tourTitle: meta.title, intro: clips[0].kind !== 'hook' ? afterTitle(clips[0].text) : `${clips[0].text} ${L === 'ru' ? TOURS.find((t) => t.id === id)?.intro ?? '' : ''}`.trim(), chapters: ch, next, sources: refs, series: SERIES }, W);
  const tg = tags(meta.title, ch, SERIES, id);

  writeFileSync(join(dir, 'chapters.txt'), chaptersText(ch) + '\n');
  writeFileSync(join(dir, 'chapters.json'), JSON.stringify(ch, null, 1) + '\n');
  writeFileSync(join(dir, `${name}.${L}.srt`), srt(cs, W));
  writeFileSync(join(dir, `${name}.${L}.vtt`), vtt(cs, W));
  writeFileSync(join(dir, 'title.txt'), title + '\n');
  writeFileSync(join(dir, 'description.txt'), desc + '\n');
  writeFileSync(join(dir, 'tags.txt'), tg.join(', ') + '\n');
  writeFileSync(join(dir, 'checklist.md'), checklist(name, title, dur, next, refs.length > 0 && SOURCES.draft !== true));

  const probs = [...checkChapters(ch, dur), ...checkCues(cs), ...checkTitle(title, W), ...checkDescription(desc)];
  console.log(`${id.padEnd(12)} ${name}: ${mmss(dur)}, ${ch.length} chapters, ${cs.length} subtitles, description ${desc.length} chars  ` +
    (probs.length ? `PROBLEMS: ${probs.join('; ')}` : 'OK'));
  if (probs.length) bad++;
}
console.log(bad ? 'SOME PROBLEMS' : 'ALL OK');
process.exit(bad ? 1 : 0);

function checklist(name: string, title: string, dur: number, next: { n: number; title: string }, sourcesFinal: boolean): string {
  const p = PROFILE;
  return `# ${title}

Файл \`${name}.mp4\`: ${p.width}×${p.height}, ${p.fps} к/с, ${mmss(dur)}. Все тексты — в этой папке.

## Загрузка (YouTube Studio)
- [ ] Доступ «Открытый»; плейлист серии (\`youtube.json\`, \`playlistUrl\`).
- [ ] Название — \`title.txt\`, описание — \`description.txt\`, теги — \`tags.txt\`.
- [ ] Аудитория: «Нет, это видео не для детей» (D-03).
- [ ] Изменённый или синтетический контент: «Нет» — голос синтезирован, но не изображает реального человека (D-05). О том, как сделана озвучка, в описании не пишем: так решил владелец.
- [ ] Категория «Образование», язык видео — ${LANG_NAME[0]}.
- [ ] Субтитры: загрузить \`${name}.${L}.srt\` как «${LANG_NAME[1]}».
${L === 'ru' ? '- [ ] Автодубляж выключить: английские ролики свои.\n' : ''}- [ ] Конечная заставка (последние 12 с затемнены): следующая экскурсия №${next.n} «${next.title}», плейлист серии, подписка, «лучшее для зрителя».
- [ ] Подсказки: 1–2, например на следующую экскурсию.
${sourcesFinal ? '' : '- [ ] Источники в описании — черновик: проверить издания в `tools/video/sources.json`, поставить `"draft": false` и пересобрать пакет.\n'}
## После обработки
- [ ] Главы видны на шкале, субтитры «${LANG_NAME[1]}» без пометки «автоматически».
- [ ] \`yt-dlp -F <адрес>\`: какие кодеки выдал YouTube (vp9/av01 или только avc1).
- [ ] «Статистика для сисадминов»: content loudness около 0 dB.
- [ ] Вписать адрес ролика в \`tools/video/youtube${L === 'ru' ? '' : `.${L}`}.json\` (\`tours.<id>.url\`) и пересобрать пакет: появятся ссылки «Следующая экскурсия».

## Обложка
- [ ] \`thumbnail.jpg\` (до 2 МБ): «Своя обложка» в Studio.
`;
}

/** The video into the package without a copy (a hard link when on the same disk). */
function place(src: string, dst: string): void {
  if (existsSync(dst)) {
    if (statSync(dst).ino === statSync(src).ino) return;
    unlinkSync(dst);
  }
  try { linkSync(src, dst); } catch { copyFileSync(src, dst); }
}

/** The thumbnail: the words of the language over the clean picture of the tour. */
function thumbArt(id: string, n: number, dir: string): void {
  const pic = join(HERE, 'thumbs', `${id}.jpg`);
  if (!existsSync(pic)) { console.log(`${id}: no ${pic}, no thumbnail`); return; }
  const tool = join(ROOT, 'out', 'video-work', 'bin', 'thumbart'), src = join(HERE, 'thumbart.swift');
  if (!existsSync(tool) || statSync(tool).mtimeMs < statSync(src).mtimeMs) {
    mkdirSync(dirname(tool), { recursive: true });
    const r = spawnSync('swiftc', ['-O', src, '-o', tool], { encoding: 'utf8' });
    if (r.status) throw new Error(r.stderr);
  }
  const r = spawnSync(tool, [pic, join(dir, 'thumbnail.jpg'), TEXTS.thumbKicker.replace('{n}', String(n)), TEXTS.tours[id].thumb.replace('\n', '|')], { encoding: 'utf8' });
  if (r.status) throw new Error(r.stderr);
}
